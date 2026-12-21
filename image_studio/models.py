"""Where each model comes from, and how to download and load it once."""
import hashlib
import logging
import os
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from functools import lru_cache
from http.client import HTTPException
from pathlib import Path

log = logging.getLogger(__name__)

CACHE = Path.home() / ".cache" / "image-studio"

_RELEASE = "https://github.com/danielgatis/rembg/releases/download/v0.0.0"

# The checksum pins the exact file.
MODELS = {
    "isnet": {
        "url": f"{_RELEASE}/isnet-general-use.onnx",
        "sha256": "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a",
        "licence": "Apache-2.0",
    },
    "birefnet-lite": {
        "url": f"{_RELEASE}/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
        "sha256": "5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333",
        "licence": "MIT",
    },
}


def fetch(name: str) -> Path:
    """Return the local model file, downloading it on first use."""
    model = MODELS[name]
    path = CACHE / f"{name}-{model['sha256'][:8]}.onnx"
    if path.exists():
        return path

    log.warning("Downloading %s to %s (first use only)", name, CACHE)
    CACHE.mkdir(parents=True, exist_ok=True)
    # Work on a private file and rename it when verified, so nobody ever loads a partial model.
    handle, partial = tempfile.mkstemp(dir=CACHE, suffix=".tmp")
    os.close(handle)
    leftover = path.with_suffix(".part")
    if leftover.exists():
        os.replace(leftover, partial)
    try:
        with open(partial, "a+b") as file:
            _download(model["url"], file)
            file.seek(0)
            digest = hashlib.file_digest(file, "sha256").hexdigest()
    except BaseException:
        os.replace(partial, leftover)  # the next call continues from here
        raise
    if digest != model["sha256"]:
        os.unlink(partial)
        raise OSError(f"The download of {name} is corrupt. Try again.")
    os.replace(partial, path)
    return path


def _download(url: str, file) -> None:
    """Write `url` to `file`, resuming after dropped connections. Gives up after 5 tries without progress."""
    stalled = 0
    while True:
        start = file.tell()
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 206:  # the server ignored Range and is sending the whole file
                    file.seek(0)
                    file.truncate()
                total = file.tell() + response.length
                shutil.copyfileobj(response, file)
            if file.tell() == total:
                return
            error = OSError(f"connection closed at {file.tell()} of {total} bytes")
        except urllib.error.HTTPError as refused:
            if refused.code == 416 and start:  # nothing left to send: the file was already complete
                return
            raise
        except (OSError, HTTPException) as caught:
            error = caught
        stalled = 0 if file.tell() > start else stalled + 1
        if stalled == 5:
            raise OSError(f"Could not download {url}: {error}") from error
        time.sleep(2 ** stalled)


@lru_cache(maxsize=None)
def session(name: str):
    """Load a model once per process, on the GPU when the installed runtime supports it."""
    try:
        import onnxruntime
    except ImportError:
        raise ImportError(
            'Models need a runtime. Install "image-studio[cpu]" or "image-studio[gpu]".'
        ) from None
    available = onnxruntime.get_available_providers()
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
    options = onnxruntime.SessionOptions()
    options.enable_cpu_mem_arena = False  # BiRefNet lite: 6.6 GB peak instead of 12.5, and memory is given back
    return onnxruntime.InferenceSession(fetch(name), options, providers=providers)
